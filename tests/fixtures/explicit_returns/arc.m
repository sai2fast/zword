/* Methods that ARC ends in a call of its runtime. */
@interface NSObject
+ (id)new;
- (id)copy;
@end
@interface Box : NSObject
@property(nonatomic, strong) id name;
@end
@implementation Box
/* No result: the jump to objc_release is the last thing it does. */
- (void)touch {
    id copy = [self.name copy];
    [copy copy];
}
/* A result, written for the return behind the last release. */
- (int)known {
    id copy = [self.name copy];
    return copy != 0;
}
@end
int main(void) {
    Box *box = [Box new];
    [box touch];
    return [box known];
}
