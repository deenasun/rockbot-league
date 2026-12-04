import Testing
@testable import RockbotKit

@Test func lettersStepLikeTeleopKey() {
    var teleop = Teleop()
    for _ in 0..<3 { teleop.press(.faster) }
    teleop.press(.left)
    teleop.press(.left)
    #expect(teleop.command == Twist(linear: 0.03, angular: 0.2))
    teleop.press(.slower)
    teleop.press(.right)
    #expect(teleop.command == Twist(linear: 0.02, angular: 0.1))
    teleop.press(.stop)
    #expect(teleop.command == .zero)
}

@Test func stepsClampToBurgerLimits() {
    var teleop = Teleop()
    for _ in 0..<40 { teleop.press(.faster) }
    for _ in 0..<40 { teleop.press(.right) }
    #expect(teleop.linear == 0.22)
    #expect(teleop.angular == -2.84)
    for _ in 0..<60 { teleop.press(.slower) }
    #expect(teleop.linear == -0.22)
}

@Test func charactersMapToKeys() {
    #expect(Teleop.Key(character: "w") == .faster)
    #expect(Teleop.Key(character: "X") == .slower)
    #expect(Teleop.Key(character: " ") == .stop)
    #expect(Teleop.Key(character: "s") == .stop)
    #expect(Teleop.Key(character: "q") == nil)
}

@Test func arrowsDriveOnlyWhileHeld() {
    var teleop = Teleop()
    teleop.hold(.up)
    teleop.hold(.left)
    #expect(teleop.command == Twist(linear: Teleop.arrowLinear, angular: Teleop.arrowAngular))
    teleop.release(.left)
    #expect(teleop.command == Twist(linear: Teleop.arrowLinear, angular: 0))
    teleop.hold(.down)
    #expect(teleop.linear == 0)
    teleop.releaseAll()
    #expect(teleop.command == .zero)
    #expect(teleop.held.isEmpty)
}

@Test func stickDrivesAndStopsWhenLetGo() {
    var teleop = Teleop()
    teleop.press(.faster)
    teleop.stick(x: 0.05, y: 0.05)
    #expect(teleop.command == Twist(linear: 0.01, angular: 0), "inside the dead zone the keys keep control")
    teleop.stick(x: -0.5, y: 1)
    #expect(teleop.command == Twist(linear: 0.22, angular: 1.42))
    teleop.stick(x: 0, y: 0)
    #expect(teleop.command == .zero)
    #expect(!teleop.stickDriving)
}
